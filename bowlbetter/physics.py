"""Physics-based trajectory validation and self-correction for bowling ball detections.

``validate_trajectory`` checks a world-coordinate trajectory against four
bowling physics rules and returns a :class:`PhysicsReport`.

``remove_physics_violations`` is the simple scalpel: drop every violating frame.

``suggest_corrections`` is smarter: for each violated frame it generates
≤ 5 candidate positions (interpolation from neighbours + Hough re-detection
at multiple sensitivities), picks the best-scoring fix, and falls back to
removal only when no candidate improves things enough.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── Physical limits ───────────────────────────────────────────────────────────
_FT_PER_S_TO_MPH = 3_600.0 / 5_280.0   # ft/s → mph conversion
_MIN_SPEED_MPH   =  5.0
_MAX_SPEED_MPH   = 25.0
_MAX_LATERAL_FT  =  0.30   # max per-frame lateral jump (ft)
_EARLY_HOOK_FT   =  0.50   # max cumulative x drift allowed in first 20 ft
_EARLY_ZONE_FT   = 20.0    # "early zone" threshold (ft downlane)
_MIN_FIX_SCORE   =  0.50   # minimum score improvement to accept a substitution


# ── Public data structure ─────────────────────────────────────────────────────

@dataclass
class PhysicsReport:
    """Violations found by :func:`validate_trajectory`.

    Each list contains the *frame index* of every frame that fails that rule.
    ``is_valid`` is True only when all four lists are empty.
    """
    monotonic_violations: list[int] = field(default_factory=list)
    speed_violations:     list[int] = field(default_factory=list)
    lateral_violations:   list[int] = field(default_factory=list)
    hook_violations:      list[int] = field(default_factory=list)
    is_valid: bool = True
    summary:  str  = "OK: All physics checks pass."


# ── Part 1 — Validator ────────────────────────────────────────────────────────

def validate_trajectory(
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> PhysicsReport:
    """Check *world_xy* (N×2, ft) against bowling physics.

    Rules
    -----
    1. **Monotonic** — y (down-lane distance) must increase every step.
    2. **Speed** — instantaneous speed must be 5–25 mph.
    3. **Lateral** — x change between consecutive frames must be ≤ 0.3 ft.
    4. **Early hook** — cumulative x drift from the starting position must be
       ≤ 0.5 ft while the ball is still in the first 20 ft of the lane.

    Parameters
    ----------
    world_xy:      (N, 2) array — columns are (x, y) in feet.
    frame_indices: (N,) int array of video frame numbers aligned to *world_xy*.
    fps:           Camera frame rate in Hz.
    """
    world_xy      = np.asarray(world_xy,      dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    N = len(world_xy)

    if N < 2 or fps <= 0:
        return PhysicsReport(
            summary=f"Skipped validation: {N} point(s), fps={fps:.1f}."
        )

    mono:    list[int] = []
    speed:   list[int] = []
    lateral: list[int] = []
    hook:    list[int] = []

    x0 = float(world_xy[0, 0])   # x at throw start — hook baseline

    for i in range(1, N):
        gap = max(1, int(frame_indices[i]) - int(frame_indices[i - 1]))
        dt  = gap / fps
        fi  = int(frame_indices[i])

        dx = float(world_xy[i, 0]) - float(world_xy[i - 1, 0])
        dy = float(world_xy[i, 1]) - float(world_xy[i - 1, 1])

        # Rule 1: y must increase
        if dy < 0:
            mono.append(fi)

        # Rule 2: speed in 5–25 mph
        speed_mph = float(np.hypot(dx, dy)) / dt * _FT_PER_S_TO_MPH
        if not (_MIN_SPEED_MPH <= speed_mph <= _MAX_SPEED_MPH):
            speed.append(fi)

        # Rule 3: lateral jump bounded
        if abs(dx) > _MAX_LATERAL_FT:
            lateral.append(fi)

        # Rule 4: early-zone hook guard
        if float(world_xy[i, 1]) < _EARLY_ZONE_FT:
            if abs(float(world_xy[i, 0]) - x0) > _EARLY_HOOK_FT:
                hook.append(fi)

    is_valid = not (mono or speed or lateral or hook)

    if is_valid:
        summary = f"OK: All physics checks pass. ({N} frames, {fps:.1f} fps)"
    else:
        parts = []
        if mono:
            parts.append(
                f"  monotonic  : {len(mono):2d} frame(s) where y decreased "
                f"(ball went backward) -- frames {mono}"
            )
        if speed:
            parts.append(
                f"  speed      : {len(speed):2d} frame(s) outside "
                f"{_MIN_SPEED_MPH}-{_MAX_SPEED_MPH} mph -- frames {speed}"
            )
        if lateral:
            parts.append(
                f"  lateral    : {len(lateral):2d} frame(s) with >0.3 ft/frame "
                f"lateral jump -- frames {lateral}"
            )
        if hook:
            parts.append(
                f"  early-hook : {len(hook):2d} frame(s) with >0.5 ft cumulative "
                f"x-drift in first {_EARLY_ZONE_FT:.0f} ft -- frames {hook}"
            )
        summary = "FAIL: Physics violations:\n" + "\n".join(parts)

    return PhysicsReport(
        monotonic_violations=mono,
        speed_violations=speed,
        lateral_violations=lateral,
        hook_violations=hook,
        is_valid=is_valid,
        summary=summary,
    )


def remove_physics_violations(
    detections: list,
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> tuple[list, np.ndarray, np.ndarray, PhysicsReport]:
    """Drop every frame that violates any physics rule.

    Returns ``(cleaned_detections, cleaned_world_xy, cleaned_indices, report)``.
    This is a simple scalpel — prefer :func:`suggest_corrections` for smarter repair.
    """
    report = validate_trajectory(world_xy, frame_indices, fps)
    bad = set(
        report.monotonic_violations + report.speed_violations
        + report.lateral_violations + report.hook_violations
    )
    if not bad:
        return (
            list(detections),
            np.asarray(world_xy,      dtype=float),
            np.asarray(frame_indices, dtype=int),
            report,
        )

    keep = np.array([int(fi) not in bad for fi in frame_indices], dtype=bool)
    return (
        [d for d in detections if int(d.frame_idx) not in bad],
        np.asarray(world_xy)[keep],
        np.asarray(frame_indices)[keep],
        report,
    )


# ── Part 2 — Self-correction helpers ──────────────────────────────────────────

def get_fps(video_path: str | Path, default: float = 30.0) -> float:
    """Read the frame rate from *video_path*; fall back to *default* if needed."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps > 0 else default


def _world_to_image(H: np.ndarray, wx: float, wy: float) -> tuple[float, float]:
    """Back-project a world (x, y) point to image pixels via H⁻¹."""
    H_inv = np.linalg.inv(H)
    v = H_inv @ np.array([wx, wy, 1.0], dtype=float)
    return float(v[0] / v[2]), float(v[1] / v[2])


def _interp_candidate(
    i: int,
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
) -> Optional[np.ndarray]:
    """Return a linearly interpolated (or extrapolated) world-xy for position *i*."""
    N = len(world_xy)
    if 0 < i < N - 1:
        fi   = int(frame_indices[i])
        f_lo = int(frame_indices[i - 1])
        f_hi = int(frame_indices[i + 1])
        t = (fi - f_lo) / max(f_hi - f_lo, 1)
        return world_xy[i - 1] + t * (world_xy[i + 1] - world_xy[i - 1])
    if i >= 2:   # extrapolate from last two real frames
        g_prev = max(1, int(frame_indices[i - 1]) - int(frame_indices[i - 2]))
        g_curr = max(1, int(frame_indices[i])     - int(frame_indices[i - 1]))
        vel = (world_xy[i - 1] - world_xy[i - 2]) / g_prev
        return world_xy[i - 1] + vel * g_curr
    return None


def _hough_candidates(
    frame_bgr: np.ndarray,
    search_box: tuple[int, int, int, int],
    H: np.ndarray,
) -> list[np.ndarray]:
    """Run Hough circle detection at four param2 values; return unique world-xy hits."""
    from bowlbetter.homography import apply_homography

    x0, y0, x1, y1 = search_box
    fh, fw = frame_bgr.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, x1), min(fh, y1)
    if x1 <= x0 or y1 <= y0:
        return []

    roi     = frame_bgr[y0:y1, x0:x1]
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    candidates: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()

    for p2 in [15, 20, 25, 30]:
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=25, param1=50, param2=p2,
            minRadius=5, maxRadius=55,
        )
        if circles is None:
            continue
        for cx_r, cy_r, r in circles[0]:
            cx = float(cx_r) + x0
            cy = float(cy_r) + y0
            key = (int(round(cx)), int(round(cy)))
            if key in seen:
                continue
            seen.add(key)
            centroid_img = np.array([cx, cy + float(r)])   # bottom of circle
            candidates.append(apply_homography(H, centroid_img))

    return candidates


def _score_candidate(
    cand: np.ndarray,
    i: int,
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
) -> float:
    """Score the improvement of *cand* over the current position at index *i*.

    Positive = better (violations fixed), negative = worse (new violations).
    Each adjacent frame pair contributes to monotonic, speed, and lateral checks.
    A smoothness bonus rewards candidates closer to the linear midpoint.
    """
    score = 0.0
    N    = len(world_xy)
    orig = world_xy[i]

    for j in ([i - 1] if i > 0 else []) + ([i + 1] if i < N - 1 else []):
        gap = max(1, abs(int(frame_indices[i]) - int(frame_indices[j])))
        dt  = gap / fps
        ref = world_xy[j]

        # monotonic — y at current frame relative to neighbour
        if j < i:   # j is the previous frame: our y should be > ref y
            dy_orig = float(orig[1])   - float(ref[1])
            dy_cand = float(cand[1])   - float(ref[1])
        else:        # j is the next frame: ref y should be > our y
            dy_orig = float(ref[1])    - float(orig[1])
            dy_cand = float(ref[1])    - float(cand[1])
        if dy_orig < 0 and dy_cand >= 0:  score += 1.0
        elif dy_orig >= 0 and dy_cand < 0: score -= 1.0

        # speed
        d_orig     = float(np.linalg.norm(orig - ref))
        d_cand     = float(np.linalg.norm(cand - ref))
        ok_o = _MIN_SPEED_MPH <= d_orig / dt * _FT_PER_S_TO_MPH <= _MAX_SPEED_MPH
        ok_c = _MIN_SPEED_MPH <= d_cand / dt * _FT_PER_S_TO_MPH <= _MAX_SPEED_MPH
        if not ok_o and ok_c:  score += 1.0
        elif ok_o and not ok_c: score -= 1.0

        # lateral
        dx_o = abs(float(orig[0]) - float(ref[0]))
        dx_c = abs(float(cand[0]) - float(ref[0]))
        if dx_o > _MAX_LATERAL_FT and dx_c <= _MAX_LATERAL_FT:  score += 1.0
        elif dx_o <= _MAX_LATERAL_FT and dx_c > _MAX_LATERAL_FT: score -= 1.0

    # smoothness bonus: closer to linear midpoint of neighbours
    if 0 < i < N - 1:
        mid    = (world_xy[i - 1] + world_xy[i + 1]) / 2.0
        d_orig = float(np.linalg.norm(orig - mid))
        d_cand = float(np.linalg.norm(cand - mid))
        if d_orig > 1e-9:
            score += 0.3 * max(0.0, 1.0 - d_cand / d_orig)

    return score


# ── Part 2 — Public self-correction function ──────────────────────────────────

def suggest_corrections(
    video_path: str | Path,
    detections: list,
    world_xy: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
    calibration_points: np.ndarray,
) -> tuple[list, np.ndarray, np.ndarray, list[dict]]:
    """Iteratively fix physics violations; return updated trajectory + change log.

    Up to **three** correction passes are attempted.  Each pass:

    1. Runs :func:`validate_trajectory` to identify violated frames.
    2. For each violated frame generates ≤ 5 candidate world-xy positions:

       - linear interpolation (or extrapolation) from neighbours;
       - Hough re-detection at param2 ∈ {15, 20, 25, 30} on the raw video
         frame (skipped gracefully when the file is unreadable).

    3. Picks the best-scoring candidate if its score ≥ 0.5; substitutes it.
    4. Re-validates; removes any frames that are *still* in violation after
       all substitutions for this pass.

    Parameters
    ----------
    video_path:           Original video file — needed for Hough re-detection.
    detections:           List of :class:`~bowlbetter.ball_detection.BallDetection`.
    world_xy:             (N, 2) world coordinates in feet, aligned to *detections*.
    frame_indices:        (N,) frame numbers aligned to *detections*.
    fps:                  Camera frame rate.
    calibration_points:   5 × 2 array (image coords) used to compute H.

    Returns
    -------
    (detections, world_xy, frame_indices, log) — all updated in place-copies.
    *log* is a list of dicts describing every substitution and removal.
    """
    from bowlbetter.ball_detection import BallDetection
    from bowlbetter.homography import apply_homography, compute_homography
    from bowlbetter.geometry import WORLD_POINTS

    video_path = Path(video_path)
    H = compute_homography(calibration_points, WORLD_POINTS)

    # Lane search box derived from calibration pin / foul-line positions
    _, pin7, pin10, fl_l, fl_r = calibration_points
    search_box = (
        max(0, int(min(pin7[0], pin10[0])) - 50),
        int(min(pin7[1], pin10[1])),
        int(max(pin7[0], pin10[0])) + 50,
        int(max(fl_l[1], fl_r[1])),
    )

    cur_dets    = list(detections)
    cur_world   = np.asarray(world_xy,     dtype=float).copy()
    cur_indices = np.asarray(frame_indices, dtype=int).copy()
    log: list[dict] = []

    for iteration in range(1, 4):
        report = validate_trajectory(cur_world, cur_indices, fps)
        if report.is_valid:
            break

        violated = sorted(set(
            report.monotonic_violations + report.speed_violations
            + report.lateral_violations + report.hook_violations
        ))

        # ── Phase A: attempt substitutions ────────────────────────────────────
        for frame_idx in violated:
            pos_arr = np.where(cur_indices == frame_idx)[0]
            if len(pos_arr) == 0:
                continue
            i = int(pos_arr[0])

            candidates: list[np.ndarray] = []

            ic = _interp_candidate(i, cur_world, cur_indices)
            if ic is not None:
                candidates.append(ic)

            # Hough re-detection (fails silently if video unreadable)
            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            cap.release()
            if ok:
                hough = _hough_candidates(frame_bgr, search_box, H)
                candidates.extend(hough[: max(0, 5 - len(candidates))])

            # Score and pick best
            best_score, best_cand = -float("inf"), None
            for cand in candidates[:5]:
                s = _score_candidate(cand, i, cur_world, cur_indices, fps)
                if s > best_score:
                    best_score, best_cand = s, cand

            if best_cand is not None and best_score >= _MIN_FIX_SCORE:
                # Substitute world position
                cur_world[i] = best_cand
                # Build a synthetic BallDetection at the back-projected image pos
                img_x, img_y = _world_to_image(H, float(best_cand[0]), float(best_cand[1]))
                orig_r = float(cur_dets[i].radius) if i < len(cur_dets) else 10.0
                new_det = BallDetection(
                    frame_idx=int(frame_idx),
                    centroid=(img_x, img_y),
                    bbox=(
                        int(img_x - orig_r), int(img_y - 2 * orig_r),
                        int(2 * orig_r),     int(2 * orig_r),
                    ),
                    area=int(3.14159 * orig_r ** 2),
                    radius=orig_r,
                    detected=True,
                    detection_method="physics_corrected",
                    visual_center=(img_x, img_y - orig_r),
                )
                for k, d in enumerate(cur_dets):
                    if int(d.frame_idx) == int(frame_idx):
                        cur_dets[k] = new_det
                        break
                log.append({
                    "iteration": iteration,
                    "frame":     int(frame_idx),
                    "action":    "substituted",
                    "score":     round(float(best_score), 3),
                    "new_world": [round(float(v), 4) for v in best_cand],
                })

        # ── Phase B: remove frames still in violation after substitutions ────
        report2   = validate_trajectory(cur_world, cur_indices, fps)
        still_bad = set(
            report2.monotonic_violations + report2.speed_violations
            + report2.lateral_violations + report2.hook_violations
        )
        for frame_idx in sorted(still_bad):
            log.append({
                "iteration": iteration,
                "frame":     int(frame_idx),
                "action":    "removed",
                "reason":    "no candidate scored above threshold after substitutions",
            })
        if still_bad:
            keep        = np.array([int(fi) not in still_bad for fi in cur_indices], dtype=bool)
            cur_world   = cur_world[keep]
            cur_indices = cur_indices[keep]
            cur_dets    = [d for d in cur_dets if int(d.frame_idx) not in still_bad]

        n_sub = sum(1 for e in log if e.get("iteration") == iteration and e["action"] == "substituted")
        n_rem = sum(1 for e in log if e.get("iteration") == iteration and e["action"] == "removed")
        if n_sub + n_rem:
            print(f"  Correction pass {iteration}: {n_sub} substituted, {n_rem} removed")

    return cur_dets, cur_world, cur_indices, log
