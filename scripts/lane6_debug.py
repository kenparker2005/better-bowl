"""Interactive debug: click lane 6 bottom corners, draw the lane outline via perspective.

Usage:
    python scripts/lane6_debug.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bowlbetter.autocalibrate import (
    DetectionFailed,
    compute_lane_outline,
    detect_foul_line,
    draw_foul_line,
    draw_lane_outline,
    estimate_vanishing_point,
)


VIDEO_PATH = "data/Img 5284.mp4"
FRAME_INDEX = 200
SAVE_PATH = Path("outputs/lane6_outline_200.png")
BACK_OF_LANE_Y = 510.0  # approximate pin-deck row in this video
FALLBACK_VP = (540.0, 200.0)  # used when VP estimation fails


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
    frame_bgr = _read_nth_frame(VIDEO_PATH, FRAME_INDEX)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    foul_line = detect_foul_line(frame_bgr)
    print(f"Detected foul line: y = {foul_line.slope:.4f} * x + {foul_line.intercept:.2f}")

    try:
        vp = estimate_vanishing_point(frame_bgr, foul_line)
        print(f"Estimated vanishing point: ({vp[0]:.1f}, {vp[1]:.1f})")
    except DetectionFailed as e:
        print(f"VP estimation failed ({e}); using fallback {FALLBACK_VP}.")
        vp = FALLBACK_VP

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(frame_rgb)
    ax.set_title(
        "Click bottom-left corner of lane 6, then bottom-right corner of lane 6\n"
        "(where its gutters meet the foul line)."
    )
    clicks = plt.ginput(n=2, timeout=0)
    plt.close(fig)

    if len(clicks) != 2:
        print(f"Expected 2 clicks, got {len(clicks)}. Aborting.")
        return 1

    bl, br = clicks
    print(f"Bottom-left:  ({bl[0]:.1f}, {bl[1]:.1f})")
    print(f"Bottom-right: ({br[0]:.1f}, {br[1]:.1f})")

    corners = compute_lane_outline(bl, br, vp, BACK_OF_LANE_Y)
    print(f"Top-left:     ({corners[3][0]:.1f}, {corners[3][1]:.1f})")
    print(f"Top-right:    ({corners[2][0]:.1f}, {corners[2][1]:.1f})")

    overlay = draw_foul_line(frame_bgr, foul_line)
    overlay = draw_lane_outline(overlay, corners)

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAVE_PATH), overlay)
    print(f"Saved {SAVE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
