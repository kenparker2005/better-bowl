"""Inspect what the ball detector is actually firing on for selected frames.

For each of frames 70, 90, 110:
  - Lane outline (yellow)
  - MOG2 cleaned foreground mask tinted magenta and blended onto the frame
  - Detected centroid as a large red circle
  - Phase 1 manual click as a green cross (uses the nearest cached frame if the exact one isn't in cache)

Saves outputs/ball_check/debug_NNN.png for NNN in {070, 090, 110}.

Usage:
    python scripts/ball_debug_inspect.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bowlbetter.autocalibrate import (
    detect_foul_line,
    draw_lane_outline,
    lane_outline_to_mask,
    load_lane_outline,
)
from bowlbetter.ball_detection import BallDetector


VIDEO_PATH = "data/Img 5284.mp4"
PHASE1_CACHE_PATH = Path("outputs/Img 5284.cache.json")
TARGET_FRAMES = (70, 90, 110)
SAVE_DIR = Path("outputs/ball_check")
BOOTSTRAP_END = 60
FOUL_LINE_FRAME = 200


def _nearest_manual(target: int, manual_by_frame: dict[int, tuple[float, float]]) -> tuple[tuple[float, float] | None, int | None]:
    if not manual_by_frame:
        return None, None
    nearest = min(manual_by_frame.keys(), key=lambda f: abs(f - target))
    return manual_by_frame[nearest], nearest


def _tint_mask(frame: np.ndarray, mask: np.ndarray, color_bgr=(255, 0, 255), strength: float = 0.5) -> np.ndarray:
    """Tint pixels where mask > 0 by the given BGR color at the given strength."""
    overlay = frame.copy()
    color_layer = np.zeros_like(frame)
    color_layer[mask > 0] = color_bgr
    return cv2.addWeighted(overlay, 1.0, color_layer, strength, 0)


def main() -> int:
    try:
        corners = load_lane_outline()
    except FileNotFoundError:
        print("No lane outline cache. Run scripts/three_click_calibration.py first.", file=sys.stderr)
        return 1
    if not PHASE1_CACHE_PATH.exists():
        print(f"No Phase 1 cache at {PHASE1_CACHE_PATH}.", file=sys.stderr)
        return 1

    cache = json.loads(PHASE1_CACHE_PATH.read_text())
    manual_clicks = np.array(cache["image_clicks"], dtype=float)
    manual_frames = np.array(cache["frame_indices"], dtype=int)
    manual_by_frame = {
        int(f): (float(p[0]), float(p[1]))
        for f, p in zip(manual_frames, manual_clicks)
    }

    # Detect foul line on frame 200 (clean view) so the lane mask can clip the approach area.
    foul_cap = cv2.VideoCapture(VIDEO_PATH)
    foul_frame = None
    for _ in range(FOUL_LINE_FRAME + 1):
        ok, foul_frame = foul_cap.read()
        if not ok:
            foul_frame = None
            break
    foul_cap.release()
    if foul_frame is None:
        print(f"Could not read frame {FOUL_LINE_FRAME}.", file=sys.stderr)
        return 1
    foul_line = detect_foul_line(foul_frame)
    print(f"Foul line: y = {foul_line.slope:+.4f} * x + {foul_line.intercept:.2f}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Cannot open video: {VIDEO_PATH}", file=sys.stderr)
        return 1

    try:
        ok, frame0 = cap.read()
        if not ok:
            print("Could not read frame 0.", file=sys.stderr)
            return 1
        lane_mask = lane_outline_to_mask(corners, frame0.shape, foul_line=foul_line)
        detector = BallDetector(lane_mask)
        detector.bootstrap(frame0)
        for _ in range(1, BOOTSTRAP_END):
            ok, f = cap.read()
            if not ok:
                break
            detector.bootstrap(f)

        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        last_target = max(TARGET_FRAMES)

        for idx in range(BOOTSTRAP_END, last_target + 1):
            ok, frame = cap.read()
            if not ok:
                break
            detection, fg = detector.detect_with_mask(frame, frame_idx=idx)

            if idx not in TARGET_FRAMES:
                continue

            overlay = _tint_mask(frame, fg, color_bgr=(255, 0, 255), strength=0.55)
            overlay = draw_lane_outline(overlay, corners)

            if detection is not None:
                cx, cy = detection.centroid
                cv2.circle(overlay, (int(round(cx)), int(round(cy))), 28, (0, 0, 255), 3)
                cv2.putText(
                    overlay, "detected", (int(cx) - 60, int(cy) - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
                )

            manual_pt, manual_frame_idx = _nearest_manual(idx, manual_by_frame)
            manual_label = None
            if manual_pt is not None:
                mx, my = manual_pt
                cv2.drawMarker(
                    overlay, (int(round(mx)), int(round(my))),
                    (0, 255, 0), cv2.MARKER_CROSS, 44, 3,
                )
                if manual_frame_idx == idx:
                    manual_label = "manual"
                else:
                    manual_label = f"manual (frame {manual_frame_idx})"
                cv2.putText(
                    overlay, manual_label, (int(mx) - 80, int(my) + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
                )

            save_path = SAVE_DIR / f"debug_{idx:03d}.png"
            cv2.imwrite(str(save_path), overlay)
            print(f"\nFrame {idx}:")
            print(f"  Saved {save_path}")
            if detection is not None:
                print(
                    f"  Detected: bbox={detection.bbox}  area={detection.area}  "
                    f"centroid=({detection.centroid[0]:.1f}, {detection.centroid[1]:.1f})"
                )
            else:
                print(f"  Detected: None")
            if manual_pt is not None:
                tag = "" if manual_frame_idx == idx else f"  (from cached frame {manual_frame_idx})"
                print(f"  Manual:   ({manual_pt[0]:.1f}, {manual_pt[1]:.1f}){tag}")
                if detection is not None:
                    err = float(np.linalg.norm(np.array(detection.centroid) - np.array(manual_pt)))
                    print(f"  Error:    {err:.1f} px")
            print(f"  FG-mask nonzero pixel count: {int(np.count_nonzero(fg))}")
    finally:
        cap.release()

    return 0


if __name__ == "__main__":
    sys.exit(main())
