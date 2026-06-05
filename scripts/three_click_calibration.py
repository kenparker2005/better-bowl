"""Three-click calibration split across two frames.

Frame 200 (clean lane, no bowler): clicks BL and BR of lane 6 + foul-line detection.
Frame 0 (pins standing): clicks the 1-pin.
Camera is stationary between the frames, so coordinates are interchangeable.

Saves outputs/three_click_calibration.png as an overlay on frame 0 (so the 7/10 projections
can be eyeballed against the standing pins). Compares against the Phase 1 manual calibration
cache when present.

Usage:
    python scripts/three_click_calibration.py
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bowlbetter.autocalibrate import (
    PIN_1_WORLD_FT,
    DetectionFailed,
    compute_lane_outline,
    compute_three_click_calibration,
    detect_foul_line,
    draw_foul_line,
    draw_lane_outline,
    estimate_vanishing_point,
    save_lane_outline,
)
from bowlbetter.homography import apply_homography


VIDEO_PATH = "data/Img 5284.mp4"
LANE_FRAME = 200    # bowler off the lane, foul line clearly visible
PINS_FRAME = 0      # pins standing
SAVE_PATH = Path("outputs/three_click_calibration.png")
CACHE_PATH = Path("outputs/Img 5284.cache.json")
BACK_OF_LANE_Y = 510.0
FALLBACK_VP = (540.0, 200.0)

# BGR colors
BLUE = (255, 0, 0)
RED = (0, 0, 255)
MAGENTA = (255, 0, 255)
ORANGE = (0, 165, 255)


def _read_nth_frame(video_path: str, n: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    try:
        idx = -1
        while idx < n:
            ok, f = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {n} from {video_path}")
            idx += 1
        return f
    finally:
        cap.release()


def _draw_cross(frame: np.ndarray, point, color, size: int = 40, thickness: int = 3) -> None:
    cv2.drawMarker(
        frame,
        (int(round(point[0])), int(round(point[1]))),
        color,
        cv2.MARKER_CROSS,
        size,
        thickness,
    )


def _label(frame: np.ndarray, text: str, anchor, color, offset=(15, -15)) -> None:
    pos = (int(round(anchor[0])) + offset[0], int(round(anchor[1])) + offset[1])
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def main() -> int:
    lane_frame = _read_nth_frame(VIDEO_PATH, LANE_FRAME)
    pins_frame = _read_nth_frame(VIDEO_PATH, PINS_FRAME)

    foul = detect_foul_line(lane_frame)
    print(f"Foul line (detected on frame {LANE_FRAME}): y = {foul.slope:+.4f} * x + {foul.intercept:.2f}")

    try:
        vp = estimate_vanishing_point(lane_frame, foul)
        print(f"Vanishing point: ({vp[0]:.1f}, {vp[1]:.1f})")
    except DetectionFailed as e:
        print(f"VP estimation failed ({e}); using fallback {FALLBACK_VP}.")
        vp = FALLBACK_VP

    # Window 1 — frame 200 — lane corners
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cv2.cvtColor(lane_frame, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"Frame {LANE_FRAME} — click bottom-left corner of lane 6, then bottom-right corner."
    )
    lane_clicks = plt.ginput(n=2, timeout=0)
    plt.close(fig)
    if len(lane_clicks) != 2:
        print(f"Expected 2 lane-corner clicks, got {len(lane_clicks)}. Aborting.")
        return 1
    bl, br = lane_clicks

    # Window 2 — frame 0 — 1-pin
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cv2.cvtColor(pins_frame, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Frame {PINS_FRAME} — click the bottom of the 1-pin (head pin).")
    pin1_clicks = plt.ginput(n=1, timeout=0)
    plt.close(fig)
    if len(pin1_clicks) != 1:
        print(f"Expected 1 1-pin click, got {len(pin1_clicks)}. Aborting.")
        return 1
    pin1 = pin1_clicks[0]

    print(f"\nClicks:")
    print(f"  BL    (frame {LANE_FRAME}): ({bl[0]:7.1f}, {bl[1]:7.1f})")
    print(f"  BR    (frame {LANE_FRAME}): ({br[0]:7.1f}, {br[1]:7.1f})")
    print(f"  1-pin (frame {PINS_FRAME}):   ({pin1[0]:7.1f}, {pin1[1]:7.1f})")

    corners = compute_lane_outline(bl, br, vp, BACK_OF_LANE_Y)
    save_lane_outline(corners)
    print(f"Lane outline cached for downstream scripts.")
    H_w2i, pin7, pin10 = compute_three_click_calibration(bl, br, pin1, vp, BACK_OF_LANE_Y)

    pin1_recovered = apply_homography(H_w2i, np.array(PIN_1_WORLD_FT))
    pin1_residual = float(np.linalg.norm(np.array(pin1) - pin1_recovered))

    print(f"\nComputed pin positions:")
    print(f"  1-pin recovered via H:  ({pin1_recovered[0]:7.1f}, {pin1_recovered[1]:7.1f})  residual={pin1_residual:.2f} px")
    print(f"  7-pin (from geometry):  ({pin7[0]:7.1f}, {pin7[1]:7.1f})")
    print(f"  10-pin (from geometry): ({pin10[0]:7.1f}, {pin10[1]:7.1f})")

    # Annotate on frame 0 so the standing pins are visible to verify the 7/10 projections.
    overlay = draw_foul_line(pins_frame, foul)
    overlay = draw_lane_outline(overlay, corners)
    _draw_cross(overlay, bl, BLUE)
    _label(overlay, "BL", bl, BLUE)
    _draw_cross(overlay, br, RED)
    _label(overlay, "BR", br, RED)
    _draw_cross(overlay, pin1, MAGENTA)
    _label(overlay, "1-pin", pin1, MAGENTA)
    _draw_cross(overlay, pin7, ORANGE)
    _label(overlay, "7-pin (computed)", pin7, ORANGE, offset=(-200, -15))
    _draw_cross(overlay, pin10, ORANGE)
    _label(overlay, "10-pin (computed)", pin10, ORANGE)

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAVE_PATH), overlay)
    print(f"\nSaved {SAVE_PATH}")

    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text())
            manual = np.array(cache["calibration_points"], dtype=float)
            manual_7 = manual[1]
            manual_10 = manual[2]
            diff_7 = float(np.linalg.norm(np.array(pin7) - manual_7))
            diff_10 = float(np.linalg.norm(np.array(pin10) - manual_10))
            print(f"\n=== Verification against Phase 1 manual calibration ===")
            print(f"  Manual 7-pin click:  ({manual_7[0]:7.1f}, {manual_7[1]:7.1f})")
            print(f"  Computed 7-pin:      ({pin7[0]:7.1f}, {pin7[1]:7.1f})   diff = {diff_7:6.2f} px")
            print(f"  Manual 10-pin click: ({manual_10[0]:7.1f}, {manual_10[1]:7.1f})")
            print(f"  Computed 10-pin:     ({pin10[0]:7.1f}, {pin10[1]:7.1f})   diff = {diff_10:6.2f} px")
        except (KeyError, json.JSONDecodeError, ValueError) as e:
            print(f"\nCould not parse Phase 1 cache: {e}")
    else:
        print(f"\n(No Phase 1 cache at {CACHE_PATH}; verification skipped.)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
