"""Interactive debug: click lane 6 corners on frame 200, detect pins on frame 0, save overlay.

Usage:
    python scripts/pins_debug.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bowlbetter.autocalibrate import (
    DetectionFailed,
    compute_lane_outline,
    dedupe_pins,
    detect_foul_line,
    detect_pins,
    draw_extended_roi,
    draw_lane_outline,
    draw_pin_blobs,
    draw_pin_blobs_distinct,
    estimate_vanishing_point,
    extended_roi_from_outline,
)


VIDEO_PATH = "data/Img 5284.mp4"
SAVE_PATH = Path("outputs/pins_detected_0.png")
RAW_PATH = Path("outputs/pins_raw_blobs_0.png")
BACK_OF_LANE_Y = 510.0
FALLBACK_VP = (540.0, 200.0)
PAD_TOP = 80.0
PAD_SIDES = 30.0
PAD_BOTTOM = 20.0
DEDUPE_MIN_DISTANCE_PX = 15.0


def _read_nth_frame(video_path: str, n: int):
    cap = cv2.VideoCapture(video_path)
    try:
        idx = -1
        while idx < n:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {n} from {video_path}")
            idx += 1
        return frame
    finally:
        cap.release()


def main() -> int:
    # Lane geometry comes from frame 200 (unobstructed).
    frame200 = _read_nth_frame(VIDEO_PATH, 200)
    foul_line = detect_foul_line(frame200)

    try:
        vp = estimate_vanishing_point(frame200, foul_line)
        print(f"Estimated vanishing point: ({vp[0]:.1f}, {vp[1]:.1f})")
    except DetectionFailed as e:
        print(f"VP estimation failed ({e}); using fallback {FALLBACK_VP}.")
        vp = FALLBACK_VP

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cv2.cvtColor(frame200, cv2.COLOR_BGR2RGB))
    ax.set_title(
        "Click bottom-left corner of lane 6, then bottom-right corner of lane 6\n"
        "(where its gutters meet the foul line). Pins are detected on frame 0."
    )
    clicks = plt.ginput(n=2, timeout=0)
    plt.close(fig)

    if len(clicks) != 2:
        print(f"Expected 2 clicks, got {len(clicks)}. Aborting.")
        return 1

    bl, br = clicks
    corners = compute_lane_outline(bl, br, vp, BACK_OF_LANE_Y)
    print(f"Lane 6 corners (BL, BR, TR, TL):")
    for label, c in zip(["BL", "BR", "TR", "TL"], corners):
        print(f"  {label}: ({c[0]:.1f}, {c[1]:.1f})")

    roi = extended_roi_from_outline(
        corners, pad_top=PAD_TOP, pad_sides=PAD_SIDES, pad_bottom=PAD_BOTTOM
    )
    print(f"Extended ROI (x_min, y_min, x_max, y_max): {roi}")

    # Pin detection on frame 0 (pins standing). Detect first, then dedupe.
    frame0 = _read_nth_frame(VIDEO_PATH, 0)
    blobs_raw = detect_pins(frame0, roi)
    print(f"\nRaw detections ({len(blobs_raw)} blobs, pre-dedupe):")
    for i, b in enumerate(blobs_raw):
        print(
            f"  [{i:2d}] centroid=({b.centroid[0]:7.2f}, {b.centroid[1]:7.2f})  "
            f"bbox={b.bbox}  area={b.area}"
        )

    overlay_raw = draw_lane_outline(frame0, corners)
    overlay_raw = draw_extended_roi(overlay_raw, roi)
    overlay_raw = draw_pin_blobs_distinct(overlay_raw, blobs_raw)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RAW_PATH), overlay_raw)
    print(f"Saved {RAW_PATH}")

    blobs = dedupe_pins(blobs_raw, min_distance_px=DEDUPE_MIN_DISTANCE_PX)
    print(f"\nAfter dedupe ({len(blobs)} blobs, min_distance={DEDUPE_MIN_DISTANCE_PX:.0f} px):")
    for i, b in enumerate(blobs):
        print(
            f"  [{i:2d}] centroid=({b.centroid[0]:7.2f}, {b.centroid[1]:7.2f})  "
            f"bbox={b.bbox}  area={b.area}"
        )

    overlay = draw_lane_outline(frame0, corners)
    overlay = draw_extended_roi(overlay, roi)
    overlay = draw_pin_blobs(overlay, blobs)

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAVE_PATH), overlay)
    print(f"Saved {SAVE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
