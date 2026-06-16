#!/usr/bin/env python3
"""
hough_debug.py — Per-frame Hough vs MOG2 comparison on frames 60-104.

Run from the repo root:
    python scripts/hough_debug.py

Saves annotated JPEG images to outputs/hough_test/:
  - Cyan  rectangle : lane search box
  - Green circle    : detected ball (Hough or MOG2 fallback)
  - Green cross     : centroid (bottom of circle, used for homography)
  - Red   cross     : reference position from cache (manual / prior auto-track)
  - White text      : frame index and detection method ("hough" | "mog2" | "none")

Reports: Hough vs MOG2 frame counts and median pixel error vs cache.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, ".")   # run from repo root without installing package

import cv2
import numpy as np

from bowlbetter.ball_detection import BallDetector, _hough_detect_ball, search_box_from_calibration

VIDEO_PATH   = Path("data/Img 5284.mp4")
CACHE_PATH   = Path("outputs/Img 5284.cache.json")
OUT_DIR      = Path("outputs/hough_test")
DETECT_START = 60
DETECT_END   = 105       # last frame index is 104 (exclusive upper bound)
SCALE        = 0.5       # save debug images at 50 % resolution


def _cross(img, pt, color, size=14, thickness=2):
    cv2.drawMarker(img, (int(round(pt[0])), int(round(pt[1]))),
                   color, cv2.MARKER_CROSS, size, thickness)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- load reference positions from cache --------------------------------
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    calib_pts = np.array(cache["calibration_points"], dtype=float)
    ref_map: dict[int, np.ndarray] = {
        int(fi): np.array(pt, dtype=float)
        for fi, pt in zip(cache["frame_indices"], cache["image_clicks"])
    }

    search_box = search_box_from_calibration(calib_pts)
    x0, y0, x1, y1 = search_box

    # ---- open video and bootstrap MOG2 --------------------------------------
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        sys.exit(f"Cannot open {VIDEO_PATH}")

    h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    full_mask = np.full((h_vid, w_vid), 255, dtype=np.uint8)
    detector  = BallDetector(full_mask, search_box=search_box)

    print(f"Bootstrapping MOG2 on frames 0-{DETECT_START - 1}...")
    for fidx in range(DETECT_START):
        ok, frame = cap.read()
        if not ok:
            break
        if fidx == 0:
            detector.bootstrap(frame)
        else:
            detector.bootstrap(frame)

    # ---- detection loop -----------------------------------------------------
    hough_count = 0
    mog2_count  = 0
    miss_count  = 0
    errors: list[float] = []
    prev_center = None

    print(f"Running Hough+MOG2 on frames {DETECT_START}-{DETECT_END - 1}...")
    for fidx in range(DETECT_START, DETECT_END):
        ok, frame = cap.read()
        if not ok:
            break

        det = detector.detect_hough_primary(frame, fidx, prev_center=prev_center)

        annotated = frame.copy()

        # --- search box (cyan) -----------------------------------------------
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (255, 255, 0), 2)

        # --- detected ball ---------------------------------------------------
        method_label = "none"
        if det is not None:
            vc  = det.visual_center
            r   = max(int(round(det.radius)), 8)
            cv2.circle(annotated, (int(round(vc[0])), int(round(vc[1]))), r, (0, 255, 0), 2)
            _cross(annotated, det.centroid, (0, 200, 0), size=12)   # centroid = bottom
            method_label = det.detection_method
            prev_center  = vc
            if det.detection_method == "hough":
                hough_count += 1
            else:
                mog2_count += 1
        else:
            miss_count += 1

        # --- reference position (red cross) ----------------------------------
        if fidx in ref_map:
            _cross(annotated, ref_map[fidx], (0, 0, 255), size=16)
            if det is not None:
                err = float(np.linalg.norm(
                    np.array(det.centroid) - ref_map[fidx]
                ))
                errors.append(err)

        # --- text HUD --------------------------------------------------------
        cv2.putText(annotated, f"Fr {fidx}  [{method_label}]",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # --- save at 50 % ----------------------------------------------------
        small = cv2.resize(annotated, (int(w_vid * SCALE), int(h_vid * SCALE)))
        cv2.imwrite(str(OUT_DIR / f"frame_{fidx:04d}.jpg"), small,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

    cap.release()

    # ---- report -------------------------------------------------------------
    total = hough_count + mog2_count
    n_frames = DETECT_END - DETECT_START
    print(f"\n=== Hough debug results (frames {DETECT_START}-{DETECT_END - 1}) ===")
    print(f"  Hough detected : {hough_count:3d} / {n_frames} frames")
    print(f"  MOG2 fallback  : {mog2_count:3d} / {n_frames} frames")
    print(f"  No detection   : {miss_count:3d} / {n_frames} frames")
    if errors:
        med = statistics.median(errors)
        mean = statistics.mean(errors)
        print(f"  Pixel error vs cache ({len(errors)} frames compared):")
        print(f"    median = {med:.1f} px   mean = {mean:.1f} px")
    print(f"  Debug images   : {OUT_DIR}/")


if __name__ == "__main__":
    main()
