"""Perspective-based ball-size model and interactive two-click calibration.

The ball's apparent radius in pixels shrinks as it travels down the lane.
This module models that foreshortening so the detector can:

  1. Constrain the Hough radius search range to ±40 % of the expected size.
  2. Draw a physics-consistent circle even when the detected radius is off.

Scale model — linear perspective:

    r(image_y) = cal_radius_px
                 * (image_y  - vp_image_y)
                 / (cal_image_y - vp_image_y)

``vp_image_y`` is the lane's vanishing point (where the two lane edges
converge), computed from the five calibration points.  Objects farther from
the camera (smaller ``image_y``) appear smaller; objects closer (larger
``image_y``) appear larger.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class BallSizeModel:
    """Perspective model for the expected ball radius at any image y position.

    Attributes
    ----------
    cal_image_y   : image y of the calibration ball centre (px).
    cal_radius_px : user-measured ball radius at that frame (px).
    vp_image_y    : vanishing-point image y (px) — the perspective apex of
                    the lane.  Always smaller than ``cal_image_y`` (above the
                    calibration frame in the image).
    """

    cal_image_y: float
    cal_radius_px: float
    vp_image_y: float

    def expected_radius(self, image_y: float) -> float:
        """Ball radius in pixels expected at ``image_y``."""
        denom = self.cal_image_y - self.vp_image_y
        if abs(denom) < 1.0:
            return self.cal_radius_px
        scale = (image_y - self.vp_image_y) / denom
        return max(self.cal_radius_px * scale, 1.0)

    def radius_ok(
        self,
        detected_radius: float,
        image_y: float,
        tolerance: float = 0.40,
    ) -> bool:
        """True when ``detected_radius`` is within ``tolerance`` of expected."""
        exp = self.expected_radius(image_y)
        if exp <= 0:
            return True
        return abs(detected_radius - exp) / exp <= tolerance

    def radius_bounds(
        self,
        image_y: float,
        tolerance: float = 0.40,
    ) -> tuple[int, int]:
        """(min_radius, max_radius) integer bounds for Hough or area filters."""
        exp = self.expected_radius(image_y)
        lo = max(3, int(exp * (1.0 - tolerance)))
        hi = max(lo + 1, int(exp * (1.0 + tolerance)))
        return lo, hi


def fit_ball_size_model(
    samples: list[tuple[float, float]],
    vp_image_y: float,
    fallback: "BallSizeModel | None" = None,
    min_samples: int = 4,
) -> "BallSizeModel":
    """Fit the perspective ball-size model to observed (image_y, radius) pairs.

    Under perspective the apparent radius is proportional to distance below the
    vanishing point:  r(y) = k * (y - vp_image_y).  We estimate the slope k
    robustly as the MEDIAN of r_i / (y_i - vp_image_y) over samples safely below
    the vanishing point, so a few bad detections don't skew the size.

    samples: (image_y, radius_px) from real detections.
    fallback: returned (or its slope reused) when there aren't enough clean
              samples to fit; lets the app keep a sane default.
    """
    pts = [(y, r) for (y, r) in samples if r > 1.0 and (y - vp_image_y) > 20.0]
    if len(pts) < min_samples:
        if fallback is not None:
            return fallback
        # Degenerate: assume a flat 12px ball at the sample mean (last resort).
        ys = [y for y, _ in samples] or [vp_image_y + 200.0]
        cal_y = float(np.median(ys))
        return BallSizeModel(cal_image_y=cal_y, cal_radius_px=12.0, vp_image_y=vp_image_y)

    ys = np.array([y for y, _ in pts])
    rs = np.array([r for _, r in pts])
    slope = float(np.median(rs / (ys - vp_image_y)))   # robust k
    cal_y = float(np.median(ys))
    cal_r = max(slope * (cal_y - vp_image_y), 1.0)
    return BallSizeModel(cal_image_y=cal_y, cal_radius_px=cal_r, vp_image_y=vp_image_y)


def _vanishing_point_y(calib_pts: np.ndarray) -> float:
    """Compute the lane's vanishing-point image y from the five calibration points.

    Intersects the left lane edge (FL_L → 7-pin) with the right edge
    (FL_R → 10-pin).  Returns a y coordinate typically above the pin row.
    """
    _, pin7, pin10, fl_l, fl_r = calib_pts

    dx1 = float(pin7[0] - fl_l[0]);  dy1 = float(pin7[1] - fl_l[1])
    dx2 = float(pin10[0] - fl_r[0]); dy2 = float(pin10[1] - fl_r[1])
    ddx = float(fl_r[0] - fl_l[0]);  ddy = float(fl_r[1] - fl_l[1])

    # Cramer's rule: solve [dx1, -dx2; dy1, -dy2] * [t, s]^T = [ddx, ddy]^T
    det = dx1 * (-dy2) - (-dx2) * dy1
    if abs(det) < 1e-6:
        # Nearly parallel lines — place VP well above the pin row
        return float(min(pin7[1], pin10[1])) - 200.0

    t = (ddx * (-dy2) - (-dx2) * ddy) / det
    return float(fl_l[1]) + t * dy1


def calibrate_ball_size(
    video_path: Path,
    cal_frame_idx: int,
    calib_pts: np.ndarray,
) -> "BallSizeModel":
    """Show ``cal_frame_idx`` and prompt two clicks (top / bottom of ball).

    Computes ``vp_image_y`` from ``calib_pts``.  Returns a
    :class:`BallSizeModel` ready for use in detection and drawing.
    """
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cal_frame_idx)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(
            f"Cannot read frame {cal_frame_idx} from {video_path}"
        )

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    vp_y = _vanishing_point_y(calib_pts)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(frame_rgb)
    if 0 < vp_y < frame_rgb.shape[0]:
        ax.axhline(
            y=vp_y, color="cyan", linewidth=0.5, linestyle="--", alpha=0.4,
            label="vanishing point",
        )
    ax.set_title(
        f"BALL SIZE CALIBRATION  (frame {cal_frame_idx})\n"
        "Click 1 = TOP of ball     Click 2 = BOTTOM of ball",
        fontsize=12,
    )
    ax.axis("off")
    plt.tight_layout()

    clicks = plt.ginput(n=2, timeout=0)
    plt.close(fig)

    if len(clicks) < 2:
        raise RuntimeError(
            "Ball size calibration requires 2 clicks (top then bottom of ball)."
        )

    top_y    = float(clicks[0][1])
    bottom_y = float(clicks[1][1])
    diameter_px = abs(bottom_y - top_y)
    if diameter_px < 4.0:
        raise RuntimeError(
            f"Ball diameter of {diameter_px:.1f} px is too small — "
            "click clearly on the top and bottom edge of the ball."
        )

    cal_y  = (top_y + bottom_y) / 2.0
    radius = diameter_px / 2.0
    return BallSizeModel(
        cal_image_y=cal_y,
        cal_radius_px=radius,
        vp_image_y=vp_y,
    )


def save_ball_size_model(path: Path, model: "BallSizeModel") -> None:
    """Persist a :class:`BallSizeModel` to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {
                "cal_image_y":   model.cal_image_y,
                "cal_radius_px": model.cal_radius_px,
                "vp_image_y":    model.vp_image_y,
            },
            f,
            indent=2,
        )


def load_ball_size_model(path: Path) -> Optional["BallSizeModel"]:
    """Load a saved model; return ``None`` if the file does not exist."""
    if not path.exists():
        return None
    with open(path) as f:
        d = json.load(f)
    return BallSizeModel(
        cal_image_y=float(d["cal_image_y"]),
        cal_radius_px=float(d["cal_radius_px"]),
        vp_image_y=float(d["vp_image_y"]),
    )
