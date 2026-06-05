"""Ball-detection debug script.

Bootstraps MOG2 on frames 0-59 (pre-throw, no ball), then detects on frames 60-120.
Stops when the detected ball reaches the back of the lane outline. Saves per-frame
overlays and a trajectory summary, and prints verification stats against the Phase 1
manual cache, broken down into three frame bands (60-80 / 80-100 / 100-120).

Usage:
    python scripts/ball_debug.py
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
from bowlbetter.ball_detection import (
    BallDetector,
    draw_ball_detection,
    draw_trajectory,
)


VIDEO_PATH = "data/Img 5284.mp4"
FOUL_LINE_FRAME = 200  # clean frame for foul-line detection
BOOTSTRAP_START = 0
BOOTSTRAP_END = 60  # exclusive — frames 0..59 feed the MOG2 background model
DETECT_START = 60
DETECT_END = 121  # exclusive — frames 60..120

# Search-box x bounds: 7-pin at x≈666, 10-pin at x≈784 from Phase 2 calibration.
# 25-pixel margin each side accounts for ball width and minor trajectory deviation.
SEARCH_X_MIN = 640
SEARCH_X_MAX = 810
SEARCH_X_MARGIN = 25  # applied inside ball_debug only, already folded into the constants above

PER_FRAME_DIR = Path("outputs/ball_check")
TRAJECTORY_PATH = Path("outputs/ball_check/trajectory.png")

PHASE1_CACHE_PATH = Path("outputs/Img 5284.cache.json")
BANDS = [("60-80", 60, 80), ("80-100", 80, 100), ("100-120", 100, 121)]


def _open_capture(video_path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    return cap


def _read_frame_at(video_path: str, n: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(video_path)
    try:
        idx = -1
        while idx < n:
            ok, frame = cap.read()
            if not ok:
                return None
            idx += 1
        return frame
    finally:
        cap.release()


def _band_stats(name: str, lo: int, hi: int, manual: dict, auto: dict) -> None:
    """Print median / mean / max pixel error and miss rate for frames in [lo, hi)."""
    band_frames = [f for f in manual if lo <= f < hi]
    n_manual = len(band_frames)
    print(f"\n  Band {name} ({lo}-{hi - 1}):")
    if n_manual == 0:
        print(f"    No manual clicks in band — skipping.")
        return
    errors: list[float] = []
    misses = 0
    for f in band_frames:
        d = auto.get(f)
        if d is None:
            misses += 1
            continue
        m = np.array(manual[f])
        errors.append(float(np.linalg.norm(np.array(d.centroid) - m)))
    detected = n_manual - misses
    miss_rate = 100.0 * misses / n_manual
    print(f"    Manual clicks: {n_manual}")
    print(f"    Auto detected: {detected} ({100.0 * detected / n_manual:.1f}%)")
    print(f"    Missed:        {misses} ({miss_rate:.1f}%)")
    if errors:
        print(
            f"    Pixel error:   median = {np.median(errors):5.1f},  "
            f"mean = {np.mean(errors):5.1f},  max = {np.max(errors):5.1f}"
        )


def main() -> int:
    try:
        corners = load_lane_outline()
    except FileNotFoundError:
        print(
            "No lane outline cache at outputs/lane6_corners.json.\n"
            "Run scripts/three_click_calibration.py first to populate it.",
            file=sys.stderr,
        )
        return 1
    print(f"Lane outline (BL, BR, TR, TL): {corners}")
    back_of_lane_y = float(min(corners[2][1], corners[3][1]))
    print(f"Back of lane (image y): {back_of_lane_y:.1f}")

    foul_frame = _read_frame_at(VIDEO_PATH, FOUL_LINE_FRAME)
    if foul_frame is None:
        print(f"Could not read frame {FOUL_LINE_FRAME} for foul-line detection.", file=sys.stderr)
        return 1
    foul_line = detect_foul_line(foul_frame)
    print(f"Foul line (frame {FOUL_LINE_FRAME}): y = {foul_line.slope:+.4f} * x + {foul_line.intercept:.2f}")

    # Search box: centroid must be between the pin deck and the foul line (y), and
    # between the 7-pin and 10-pin x positions (with margin).
    foul_y = int(round(foul_line.y_at(540)))  # centre of frame
    search_box = (SEARCH_X_MIN, back_of_lane_y, SEARCH_X_MAX, foul_y)
    print(
        f"Search box: x=[{SEARCH_X_MIN}, {SEARCH_X_MAX}], "
        f"y=[{int(back_of_lane_y)}, {foul_y}] (pin deck to foul line)"
    )

    cap = _open_capture(VIDEO_PATH)
    try:
        ok, frame0 = cap.read()
        if not ok:
            print("Could not read frame 0.", file=sys.stderr)
            return 1
        lane_mask = lane_outline_to_mask(corners, frame0.shape, foul_line=foul_line)
        detector = BallDetector(lane_mask, search_box=search_box)
        detector.bootstrap(frame0)  # frame 0 already consumed
        for idx in range(1, BOOTSTRAP_END):
            ok, frame = cap.read()
            if not ok:
                break
            detector.bootstrap(frame)
        print(f"Bootstrapped MOG2 on frames {BOOTSTRAP_START}-{BOOTSTRAP_END - 1}.")

        PER_FRAME_DIR.mkdir(parents=True, exist_ok=True)
        detections: list = []  # parallel to frames_processed
        frames_processed: list[int] = []
        first_frame_for_trajectory: np.ndarray | None = None
        stop_frame: int | None = None

        for idx in range(DETECT_START, DETECT_END):
            ok, frame = cap.read()
            if not ok:
                break
            if first_frame_for_trajectory is None:
                first_frame_for_trajectory = frame.copy()

            det = detector.detect(frame, frame_idx=idx)

            overlay = draw_lane_outline(frame, corners)
            if det is not None:
                overlay = draw_ball_detection(overlay, det)
            cv2.imwrite(str(PER_FRAME_DIR / f"frame_{idx:03d}.png"), overlay)

            detections.append(det)
            frames_processed.append(idx)

            if det is not None and det.centroid[1] <= back_of_lane_y:
                stop_frame = idx
                print(f"Ball reached back of lane at frame {idx}; stopping detection.")
                break
    finally:
        cap.release()

    n_total = len(frames_processed)
    n_detected = sum(1 for d in detections if d is not None)
    print(f"\nProcessed {n_total} frames; {n_detected} produced a detection ({100.0 * n_detected / max(n_total, 1):.1f}%).")
    if stop_frame is not None:
        print(f"Stopped at frame {stop_frame} (ball at or past back of lane).")

    if first_frame_for_trajectory is not None:
        traj = draw_lane_outline(first_frame_for_trajectory, corners)
        traj = draw_trajectory(traj, detections)
        cv2.imwrite(str(TRAJECTORY_PATH), traj)
        print(f"Saved {TRAJECTORY_PATH}")

    # Verification against Phase 1 manual clicks
    if not PHASE1_CACHE_PATH.exists():
        print(f"\nNo Phase 1 cache at {PHASE1_CACHE_PATH}; skipping verification.")
        return 0

    cache = json.loads(PHASE1_CACHE_PATH.read_text())
    manual_clicks = np.array(cache["image_clicks"], dtype=float)
    manual_frames = np.array(cache["frame_indices"], dtype=int)
    manual_by_frame: dict[int, tuple[float, float]] = {
        int(f): (float(p[0]), float(p[1]))
        for f, p in zip(manual_frames, manual_clicks)
        if DETECT_START <= int(f) < DETECT_END
    }
    auto_by_frame = {d.frame_idx: d for d in detections if d is not None}

    print(f"\n=== Verification against Phase 1 manual clicks ===")
    print(f"  Manual clicks in window: {len(manual_by_frame)}")
    for name, lo, hi in BANDS:
        _band_stats(name, lo, hi, manual_by_frame, auto_by_frame)

    return 0


if __name__ == "__main__":
    sys.exit(main())
