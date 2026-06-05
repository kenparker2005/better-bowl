"""Calibration: load frame 0, collect 5 clicks via matplotlib ginput, compute H."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from bowlbetter.geometry import WORLD_POINTS
from bowlbetter.homography import compute_homography


CALIBRATION_LABELS = [
    "1-pin (bottom)",
    "7-pin (bottom)",
    "10-pin (bottom)",
    "Foul line, LEFT corner",
    "Foul line, RIGHT corner",
]


def read_first_frame(video_path: str | Path) -> np.ndarray:
    """Open the video and return frame 0 as an RGB uint8 array."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Could not read frame 0 from {video_path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def collect_calibration_clicks(frame: np.ndarray) -> np.ndarray:
    """Show the frame and collect 5 calibration clicks via matplotlib ginput."""
    fig, ax = plt.subplots()
    ax.imshow(frame)
    instructions = "CALIBRATION — click in order:\n" + "\n".join(
        f"{i + 1}) {label}" for i, label in enumerate(CALIBRATION_LABELS)
    )
    ax.set_title(instructions)

    clicks = plt.ginput(n=5, timeout=0)
    plt.close(fig)

    if len(clicks) != 5:
        raise RuntimeError(f"Expected 5 calibration clicks, got {len(clicks)}")
    return np.array(clicks, dtype=float)


def calibrate(video_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Run calibration end-to-end. Prints the clicks and returns (H, image_points)."""
    frame = read_first_frame(video_path)
    image_points = collect_calibration_clicks(frame)

    print("Calibration clicks (pixel coordinates):")
    for label, (x, y) in zip(CALIBRATION_LABELS, image_points):
        print(f"  {label:30s}  ({x:7.2f}, {y:7.2f})")

    H = compute_homography(image_points, WORLD_POINTS)
    return H, image_points
