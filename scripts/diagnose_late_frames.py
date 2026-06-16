"""Diagnose why ball detection stops at y~53 ft instead of reaching the pin deck.

Reproduces the main-pass detector state for frames 60..119 (matching pipeline.py),
then for the inspection frames (112, 115, 117, 119) prints:
  - is the ball detected by Hough primary / MOG2 fallback / nothing
  - centroid_y vs stop_y vs search_box.y_min
  - whether stop_at_pin_deck would fire
  - world (x, y) coordinates of any detection

Saves annotated debug images to outputs/ball_check/debug_NNN.png with:
  - the search box drawn in green
  - the stop_y line drawn in red
  - any detection drawn with bbox + centroid cross
  - frame index + status label in the top-left
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bowlbetter.ball_detection import (  # noqa: E402
    BallDetector,
    search_box_from_calibration,
)
from bowlbetter.ball_size import BallSizeModel  # noqa: E402
from bowlbetter.geometry import WORLD_POINTS  # noqa: E402
from bowlbetter.homography import apply_homography, compute_homography  # noqa: E402

VIDEO_PATH = ROOT / "data" / "Img 5284.mp4"
CACHE_PATH = ROOT / "outputs" / "Img 5284.cache.json"
BALLSIZE_PATH = ROOT / "outputs" / "Img 5284.ballsize.json"
OUT_DIR = ROOT / "outputs" / "ball_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INSPECT_FRAMES = {112, 115, 117, 119}
DETECT_START = 60
DETECT_END = 120  # iterate to 119 inclusive


def _load_ball_size_model() -> BallSizeModel:
    """Use cached .ballsize.json if present; otherwise the last known good values
    from the most recent interactive calibration (image y=562, r=65.4 px, vp=432)."""
    if BALLSIZE_PATH.exists():
        with open(BALLSIZE_PATH) as f:
            d = json.load(f)
        return BallSizeModel(
            cal_image_y=float(d["cal_image_y"]),
            cal_radius_px=float(d["cal_radius_px"]),
            vp_image_y=float(d["vp_image_y"]),
        )
    print(
        "Note: no .ballsize.json found; using last-known values from run_log.txt "
        "(cal_image_y=562, cal_radius_px=65.4, vp_image_y=432)"
    )
    return BallSizeModel(cal_image_y=562.0, cal_radius_px=65.4, vp_image_y=432.0)


def main() -> int:
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    calib_pts = np.array(cache["calibration_points"], dtype=float)

    search_box = search_box_from_calibration(calib_pts)
    x_min, y_min, x_max, y_max = search_box
    stop_y = y_min - 5  # current stop condition after Fix A
    H = compute_homography(calib_pts, WORLD_POINTS)
    size_model = _load_ball_size_model()

    print(f"Search box: x=[{x_min}, {x_max}]  y=[{y_min}, {y_max}]")
    print(f"stop_y = y_min - 5 = {stop_y}")
    print(f"Inspecting frames: {sorted(INSPECT_FRAMES)}")
    print()

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {VIDEO_PATH}")

    try:
        ok, frame0 = cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame 0")
        h, w = frame0.shape[:2]
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        detector = BallDetector(
            full_mask, search_box=search_box, size_model=size_model,
        )
        detector.bootstrap(frame0)

        # Bootstrap through frame DETECT_START - 1
        for _ in range(1, DETECT_START):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Video ended during bootstrap")
            detector.bootstrap(frame)

        # Main pass: detect frames DETECT_START..DETECT_END-1
        prev_center: tuple[float, float] | None = None
        stop_fired_at: int | None = None

        for idx in range(DETECT_START, DETECT_END):
            ok, frame = cap.read()
            if not ok:
                print(f"frame {idx:3d}: VIDEO ENDED")
                break

            det = detector.detect_hough_primary(frame, idx, prev_center)

            # Track what the pipeline would have done:
            stopped_here = False
            if stop_fired_at is None and det is not None and det.centroid[1] <= stop_y:
                stopped_here = True
                stop_fired_at = idx

            inspect = idx in INSPECT_FRAMES
            if inspect:
                print(f"--- frame {idx} ---")
                if det is None:
                    print("  detection: NONE (neither Hough nor MOG2 found a ball)")
                else:
                    cx_v, cy_v = det.visual_center
                    cx_c, cy_c = det.centroid
                    wx, wy = apply_homography(H, np.array([cx_c, cy_c]))
                    print(f"  method:      {det.detection_method}")
                    print(f"  visual_center: ({cx_v:.1f}, {cy_v:.1f})  radius={det.radius:.1f}")
                    print(f"  centroid:      ({cx_c:.1f}, {cy_c:.1f})  (bottom-of-ball)")
                    print(f"  world:         ({wx:.2f}, {wy:.2f}) ft")
                    print(f"  centroid_y={cy_c:.1f}  stop_y={stop_y}  "
                          f"y_min={y_min}  diff(centroid_y - stop_y)={cy_c - stop_y:+.1f}")
                    print(f"  stop_at_pin_deck would fire: "
                          f"{'YES (centroid_y <= stop_y)' if cy_c <= stop_y else 'no'}")

                # Save debug image regardless of detection
                annotated = frame.copy()
                cv2.rectangle(
                    annotated, (x_min, y_min), (x_max, y_max),
                    (0, 255, 0), 2,
                )
                cv2.line(
                    annotated, (x_min - 30, stop_y), (x_max + 30, stop_y),
                    (0, 0, 255), 2,
                )
                cv2.putText(
                    annotated, f"stop_y={stop_y}",
                    (x_max + 35, stop_y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )
                if det is not None:
                    bx, by, bw_, bh_ = det.bbox
                    cv2.rectangle(annotated, (bx, by), (bx + bw_, by + bh_),
                                  (0, 255, 255), 2)
                    cv2.drawMarker(
                        annotated,
                        (int(round(det.centroid[0])), int(round(det.centroid[1]))),
                        (0, 0, 255), cv2.MARKER_CROSS, 16, 2,
                    )
                    label = f"f{idx} {det.detection_method}  cy={det.centroid[1]:.0f}"
                else:
                    label = f"f{idx} NO DETECTION"
                if stopped_here:
                    label += "   <-- STOP fires"
                cv2.putText(
                    annotated, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
                )
                out_path = OUT_DIR / f"debug_{idx:03d}.png"
                cv2.imwrite(str(out_path), annotated)
                print(f"  saved: {out_path.relative_to(ROOT)}")
                print()

            if det is not None:
                prev_center = det.visual_center

        print()
        if stop_fired_at is not None:
            print(f"stop_at_pin_deck would have fired first at frame {stop_fired_at}")
        else:
            print("stop_at_pin_deck did not fire in any inspected frame")
    finally:
        cap.release()

    return 0


if __name__ == "__main__":
    sys.exit(main())
