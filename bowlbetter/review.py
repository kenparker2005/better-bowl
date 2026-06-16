"""Interactive per-frame review of auto-tracked ball detections.

Usage: run via ``run.py --auto-track --review``.  Steps through each detected
frame in a matplotlib window.  Keys:
  Y  — detection is correct, keep it
  N  — wrong; click the actual ball center (redraws circle in blue)
  S  — skip this frame (removes it from the trajectory)

Corrections are saved to outputs/<stem>.corrections.json and applied
automatically on subsequent ``--auto-track`` runs.
"""

import json
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from bowlbetter.ball_detection import BallDetection, apply_corrections


def _read_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame


def _review_one_frame(
    frame_rgb,
    det: BallDetection,
    i: int,
    total: int,
) -> tuple[str, Optional[tuple[float, float]], float]:
    """Show one detection frame.  Return (status, center_or_None, radius).

    status is ``'confirmed'``, ``'corrected'``, or ``'skipped'``.
    center is the visual centre ``(cx, cy)`` or ``None`` for skipped.
    """
    r = max(float(det.radius), 8.0)
    # Fall back to physics-based expected radius when detector radius is off.
    if det.expected_radius is not None:
        exp_r = float(det.expected_radius)
        if exp_r > 0 and abs(r - exp_r) / exp_r > 0.40:
            r = max(exp_r, 8.0)
    vc = det.visual_center

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(frame_rgb)
    ax.add_patch(Circle(vc, r, color="lime", fill=False, linewidth=2))
    ax.set_title(
        f"Frame {det.frame_idx}  ({i + 1} of {total})"
        "     Y = yes     N = wrong (click to correct)     S = skip",
        fontsize=11,
    )
    ax.axis("off")
    plt.tight_layout()

    state: dict = {"key": None}

    def on_key(event) -> None:
        k = (event.key or "").lower()
        if k in ("y", "n", "s"):
            state["key"] = k
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=True)

    key = state["key"] or "y"

    if key == "n":
        return _capture_correction(frame_rgb, det, i, total)
    if key == "s":
        return "skipped", None, r
    return "confirmed", vc, r


def _capture_correction(
    frame_rgb,
    det: BallDetection,
    i: int,
    total: int,
) -> tuple[str, Optional[tuple[float, float]], float]:
    """Open a click-capture window; user clicks the correct ball centre."""
    r = max(float(det.radius), 8.0)
    if det.expected_radius is not None:
        exp_r = float(det.expected_radius)
        if exp_r > 0 and abs(r - exp_r) / exp_r > 0.40:
            r = max(exp_r, 8.0)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(frame_rgb)
    # Faint dashed gray circle shows the auto-detected position
    ax.add_patch(Circle(
        det.visual_center, r,
        color="gray", fill=False, linewidth=1, linestyle="--", alpha=0.5,
    ))
    ax.set_title(
        f"Frame {det.frame_idx}  ({i + 1} of {total})"
        "     Click the ball centre",
        fontsize=11,
    )
    ax.axis("off")
    plt.tight_layout()

    pts = plt.ginput(1, timeout=0)
    if not pts:
        plt.close(fig)
        # No click — treat as confirmed with original position
        return "confirmed", det.visual_center, r

    cx, cy = float(pts[0][0]), float(pts[0][1])
    ax.add_patch(Circle((cx, cy), r, color="blue", fill=False, linewidth=2))
    fig.canvas.draw()
    plt.pause(0.6)
    plt.close(fig)

    return "corrected", (cx, cy), r


def review_detections(
    video_path: Path,
    detections: list[BallDetection],
    corrections_path: Path,
) -> dict[str, dict]:
    """Interactively review each detected frame.  Save and return corrections dict.

    Loads any pre-existing corrections from ``corrections_path`` and applies them
    to the display so re-reviews start from the current ground truth (corrected
    positions show the corrected circle, skipped frames are omitted entirely).

    Returns the merged corrections dict (pre-existing + new decisions).
    Keys are ``str(frame_idx)``.  Values::

        confirmed: {"status": "confirmed", "center": [x, y], "radius": r}
        corrected: {"status": "corrected", "center": [x, y], "radius": r}
        skipped:   {"status": "skipped"}
    """
    if matplotlib.get_backend().lower() == "agg":
        raise RuntimeError(
            "--review requires an interactive matplotlib backend. "
            "Currently using 'Agg' (headless). "
            "Set MPLBACKEND=TkAgg or run in a desktop environment."
        )

    existing: dict[str, dict] = {}
    if corrections_path.exists():
        with open(corrections_path) as f:
            existing = json.load(f)

    # Apply existing corrections so re-reviews start from current ground truth.
    display_dets = apply_corrections(detections, existing) if existing else list(detections)
    real_dets = [d for d in display_dets if d.detected]
    total = len(real_dets)

    print(f"\n=== REVIEW ({total} frames to review) ===")
    print("  Y = correct   N = wrong (click to fix)   S = skip\n")

    corrections: dict[str, dict] = dict(existing)

    for i, det in enumerate(real_dets):
        try:
            frame_bgr = _read_frame(Path(video_path), det.frame_idx)
        except (RuntimeError, FileNotFoundError) as exc:
            print(f"  Frame {det.frame_idx}: read error ({exc}); auto-skipped")
            corrections[str(det.frame_idx)] = {"status": "skipped"}
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        status, center, radius = _review_one_frame(frame_rgb, det, i, total)

        key = str(det.frame_idx)
        if status == "skipped":
            corrections[key] = {"status": "skipped"}
            print(f"  Frame {det.frame_idx}: skipped")
        elif status == "corrected":
            corrections[key] = {
                "status": "corrected",
                "center": [center[0], center[1]],
                "radius": radius,
            }
            print(
                f"  Frame {det.frame_idx}: corrected → "
                f"({center[0]:.1f}, {center[1]:.1f})"
            )
        else:
            corrections[key] = {
                "status": "confirmed",
                "center": [det.visual_center[0], det.visual_center[1]],
                "radius": float(det.radius),
            }

        # Save incrementally so a partially completed review is not lost.
        corrections_path.parent.mkdir(parents=True, exist_ok=True)
        with open(corrections_path, "w") as f:
            json.dump(corrections, f, indent=2)

    n_confirmed = sum(1 for v in corrections.values() if v.get("status") == "confirmed")
    n_corrected = sum(1 for v in corrections.values() if v.get("status") == "corrected")
    n_skipped   = sum(1 for v in corrections.values() if v.get("status") == "skipped")
    print(
        f"\nReview complete: {n_confirmed} confirmed, "
        f"{n_corrected} corrected, {n_skipped} skipped"
    )
    print(f"Corrections saved: {corrections_path}")
    return corrections
