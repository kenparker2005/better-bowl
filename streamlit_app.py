"""Streamlit web app: upload a bowling shot, tap 5 calibration points, see analysis.

Run with:
    streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501

Then from a phone on the same wifi: open  http://<laptop-lan-ip>:8501

v1 uses straight 5-point manual calibration (BL, BR, 1-pin, 7-pin, 10-pin)
because auto-detected foul-line/lane-edge geometry breaks when the camera is
angled relative to the lane.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pandas as pd

from bowlbetter.analysis_video import render_analysis_video
from bowlbetter.autocalibrate import (
    build_calib_pts_from_lane_quad,
    detect_lane_quad,
)
from bowlbetter.ball_detection import (
    detect_ball_in_window,
    refine_ball_center,
    search_box_from_calibration,
)
from bowlbetter.ball_size import BallSizeModel, fit_ball_size_model
from bowlbetter.geometry import HALF_LANE_FT, PIN_DISTANCE_FT, WORLD_POINTS
from bowlbetter.homography import apply_homography, compute_homography
from bowlbetter.kinematics import (
    densify_trajectory,
    fit_trajectory,
    gate_detections,
    robust_speed_mph,
    smooth_radius_curve,
    speed_profile,
    trajectory_metrics,
)
from bowlbetter.physics import get_fps
from bowlbetter.plotting import plot_top_down

_GENERIC_ERROR = "Couldn't analyze this video. Try a different calibration frame or upload a clearer shot."

# Four lane corners (clockwise from bottom-left), the calibration the app uses.
_LANE_CORNERS = ["BL", "BR", "TR", "TL"]
_LANE_CORNER_HELP = {
    "BL": "BOTTOM-LEFT corner of the lane — where the foul line meets the LEFT gutter.",
    "BR": "BOTTOM-RIGHT corner of the lane — where the foul line meets the RIGHT gutter.",
    "TR": "BACK-RIGHT corner of the lane — where the lane meets the pin deck on the RIGHT.",
    "TL": "BACK-LEFT corner of the lane — where the lane meets the pin deck on the LEFT.",
}

# Zoom-calibration: after a rough click, a square crop of this half-size (px in
# the original frame) is magnified for a precise second click. half-size sets
# how far the rough click may be from the true point (must be < half-size).
_ZOOM_HALF_PX = 100
_ZOOM_DISPLAY_WIDTH = 440   # the crop is shown this wide → ~2.2x magnification

# Displayed image width. Larger = more precise clicks on distant pins (the
# homography is hypersensitive to pin-click error), at the cost of more
# on-screen scrolling. streamlit-image-coordinates returns clicks in RENDERED
# CSS-pixel space, so we scale them back to original-frame coordinates after.
_DISPLAY_WIDTH = 600

# Reference calibration for the bundled sample video (data/Img 5284.mp4),
# in WORLD_POINTS order [1-pin, 7-pin, 10-pin, BL, BR] image px. Lets a user
# see the full correct analysis without fighting manual click precision.
_REFERENCE_CALIB = {
    "Img 5284": np.array([
        [726.61, 499.85],   # 1-pin
        [674.39, 498.40],   # 7-pin
        [781.73, 495.50],   # 10-pin
        [65.20, 808.80],    # BL
        [699.05, 811.70],   # BR
    ]),
}

# Default ball-size model — v1 hack to skip the interactive 2-click calibration
# in bowlbetter/ball_size.py. cal_image_y + cal_radius_px taken from the test
# video data/Img 5284.mp4's hand-tuned calibration; vp_image_y is computed
# per-video from calib_pts. Works for phone-from-behind shots; off for very
# different camera setups. v2: 4th tap for ball-size, or auto-detect.
_DEFAULT_CAL_IMAGE_Y = 664.8
_DEFAULT_CAL_RADIUS_PX = 24.0


def _save_upload_to_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(uploaded_file.read())
        return Path(f.name)


def _frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 1)


def _extract_frame_at(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _draw_quad_overlay(
    frame_rgb: np.ndarray, corners: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Draw the lane quad (when all 4 present) plus each placed corner + label."""
    out = frame_rgb.copy()
    if all(c in corners for c in _LANE_CORNERS):
        pts = np.array([corners[c] for c in _LANE_CORNERS], np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 255), thickness=3)
    for label, (x, y) in corners.items():
        cv2.circle(out, (int(x), int(y)), 10, (255, 0, 255), 3)
        cv2.putText(
            out, label, (int(x) + 14, int(y) + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA,
        )
    return out


def zoom_crop_box(
    center: tuple[float, float],
    frame_shape: tuple[int, ...],
    half_size: int = _ZOOM_HALF_PX,
) -> tuple[int, int, int, int]:
    """Square crop (x0, y0, x1, y1) of side 2*half_size around ``center``,
    shifted to stay fully inside the frame. Used to magnify a rough click."""
    h, w = frame_shape[:2]
    side = min(2 * half_size, w, h)
    cx, cy = center
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    return (x0, y0, x0 + side, y0 + side)


def fine_click_to_image(
    fine_xy: tuple[float, float],
    crop_box: tuple[int, int, int, int],
    display_width: int,
) -> tuple[float, float]:
    """Map a click on the magnified crop (rendered at ``display_width`` px) back
    to original-frame coordinates. The crop is square, shown aspect-preserved,
    so a single scale applies to both axes."""
    x0, y0, x1, _ = crop_box
    scale = (x1 - x0) / display_width
    return (x0 + float(fine_xy[0]) * scale, y0 + float(fine_xy[1]) * scale)


def _zoom_capture_point(
    display_rgb: np.ndarray, frame_shape: tuple[int, ...], key_prefix: str, prompt: str,
) -> tuple[float, float] | None:
    """Two-stage zoom capture of ONE point: rough click on ``display_rgb``, then a
    precise click on a magnified crop. Returns (x, y) in original-frame coords
    when done, else None. Coarse click is held in session state per key_prefix.
    """
    coarse_key = f"{key_prefix}_coarse"
    coarse = st.session_state.get(coarse_key)

    if coarse is None:
        st.caption("Step 1: rough click near it — you'll fine-tune on a zoom next.")
        result = streamlit_image_coordinates(
            display_rgb, key=f"{key_prefix}_c", width=_DISPLAY_WIDTH,
        )
        if result is not None:
            scale = frame_shape[1] / _DISPLAY_WIDTH
            st.session_state[coarse_key] = (
                float(result["x"]) * scale, float(result["y"]) * scale,
            )
            st.rerun()
        return None

    st.caption("Step 2: click the EXACT spot. Red cross = your rough click.")
    box = zoom_crop_box(coarse, frame_shape)
    x0, y0, x1, y1 = box
    crop = display_rgb[y0:y1, x0:x1].copy()
    cv2.drawMarker(
        crop, (int(round(coarse[0] - x0)), int(round(coarse[1] - y0))),
        (255, 0, 0), cv2.MARKER_CROSS, 24, 2,
    )
    result = streamlit_image_coordinates(crop, key=f"{key_prefix}_f", width=_ZOOM_DISPLAY_WIDTH)
    if result is not None:
        st.session_state.pop(coarse_key, None)
        return fine_click_to_image((result["x"], result["y"]), box, _ZOOM_DISPLAY_WIDTH)
    return None


def _reset_lane_calibration() -> None:
    st.session_state.pop("lane_corners", None)
    st.session_state.pop("corner_target", None)
    st.session_state.pop("calibration_confirmed", None)
    for k in list(st.session_state.keys()):
        if k.startswith("corner_") and k.endswith("_coarse"):
            st.session_state.pop(k, None)


def _draw_calibration_preview(
    frame_rgb: np.ndarray, calib_pts: np.ndarray,
) -> np.ndarray | None:
    """Overlay the projected lane outline and the 5 click positions on the frame."""
    try:
        H_i2w = compute_homography(calib_pts, WORLD_POINTS)
        H_w2i = np.linalg.inv(H_i2w)
    except np.linalg.LinAlgError:
        return None

    out = frame_rgb.copy()

    # Project the lane outline corners (world space) to image space.
    world_corners = np.array([
        [-HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, 0.0],
        [HALF_LANE_FT, PIN_DISTANCE_FT],
        [-HALF_LANE_FT, PIN_DISTANCE_FT],
    ])
    img_corners = np.array([apply_homography(H_w2i, p) for p in world_corners])
    pts = np.array(
        [[int(round(x)), int(round(y))] for x, y in img_corners], dtype=np.int32,
    )
    cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 255), thickness=4)

    # Re-mark the 5 user-clicked positions.
    labels = ["1", "7", "10", "BL", "BR"]
    for (x, y), label in zip(calib_pts, labels):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(out, (cx, cy), 14, (255, 0, 255), 3)
        cv2.putText(
            out, label, (cx + 18, cy + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2, cv2.LINE_AA,
        )
    return out


def _vanishing_point_y_from_calib_pts(calib_pts: np.ndarray) -> float:
    """Image-y of where left and right lane edges converge. Mirrors the helper in ball_size.py."""
    _, pin7, pin10, fl_l, fl_r = calib_pts
    dx1 = float(pin7[0] - fl_l[0]); dy1 = float(pin7[1] - fl_l[1])
    dx2 = float(pin10[0] - fl_r[0]); dy2 = float(pin10[1] - fl_r[1])
    ddx = float(fl_r[0] - fl_l[0]); ddy = float(fl_r[1] - fl_l[1])
    det = dx1 * (-dy2) - (-dx2) * dy1
    if abs(det) < 1e-6:
        return float(min(pin7[1], pin10[1])) - 200.0
    t = (ddx * (-dy2) - (-dx2) * ddy) / det
    return float(fl_l[1]) + t * dy1


def _ball_size_model(calib_pts: np.ndarray) -> BallSizeModel:
    """Default perspective ball-size model (skips the interactive 2-click step).

    cal_image_y / cal_radius_px are hand-tuned defaults; vp_image_y is computed
    per-video from calib_pts so the foreshortening scale tracks the camera.
    """
    return BallSizeModel(
        cal_image_y=_DEFAULT_CAL_IMAGE_Y,
        cal_radius_px=_DEFAULT_CAL_RADIUS_PX,
        vp_image_y=_vanishing_point_y_from_calib_pts(calib_pts),
    )


def _detect_world_trajectory(
    video_path: Path, calib_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, BallSizeModel, dict[int, float], dict[int, tuple[float, float]]]:
    """Two-pass detection -> data-fitted size model -> world contact trajectory.

    Returns (world_xy [N,2], frame_indices [N], size_model, radius_by_frame,
    center_by_frame) BEFORE gating. World positions use each detection's
    bottom-contact point (on the lane plane) so the homography and metrics stay
    accurate. radius_by_frame maps each detection frame to its MEASURED ball
    radius (px); center_by_frame maps it to the REFINED ball center (px), snapped
    onto the true ball so the drawn circle sits symmetrically on it.

    Bypasses run_pipeline's physics-correction stage, which deletes good
    early-ball frames when out-of-lane false positives poison its statistics.
    """
    H = compute_homography(calib_pts, WORLD_POINTS)
    default_model = _ball_size_model(calib_pts)
    vp_y = _vanishing_point_y_from_calib_pts(calib_pts)

    search_box = search_box_from_calibration(calib_pts)
    early_box = (500, search_box[1], 850, search_box[3])

    dets = []
    try:
        dets += detect_ball_in_window(
            video_path, early_box, detect_start=30, detect_end=60,
            max_area=8000, stop_at_pin_deck=False, use_hough=False, size_model=default_model,
        )
    except RuntimeError:
        pass
    try:
        dets += detect_ball_in_window(video_path, search_box, size_model=default_model)
    except RuntimeError:
        pass

    dets.sort(key=lambda d: d.frame_idx)
    if not dets:
        return np.zeros((0, 2)), np.zeros(0, dtype=int), default_model, {}, {}

    world_all = [apply_homography(H, np.array(d.centroid)) for d in dets]
    frames_all = np.array([d.frame_idx for d in dets], dtype=int)
    radius_by_frame = {
        int(d.frame_idx): float(d.radius)
        for d in dets if d.radius and d.radius > 1.0
    }

    # Fit the ball-size model to the ACTUAL detected radii (in-lane only, so the
    # out-of-lane false positives don't skew it). Gives the right ball size at
    # every depth instead of a hardcoded default tuned to one video.
    samples = [
        (d.visual_center[1], d.radius)
        for d, w in zip(dets, world_all)
        if d.radius and d.radius > 1.0 and abs(w[0]) < 2.0 and 0.0 < w[1] < 62.0
    ]
    model = fit_ball_size_model(samples, vp_y, fallback=default_model)

    # Re-read detection frames and snap each circle center onto the actual ball
    # (the detection centroid is dragged off-center by the motion-blur trail).
    # Wild snaps are rejected so this only ever sharpens the center.
    det_by_frame = {int(d.frame_idx): d for d in dets}
    last_frame = max(det_by_frame)
    center_by_frame: dict[int, tuple[float, float]] = {}
    cap = cv2.VideoCapture(str(video_path))
    idx = 0
    try:
        while idx <= last_frame:
            ok, frame = cap.read()
            if not ok:
                break
            d = det_by_frame.get(idx)
            if d is not None:
                exp_r = model.expected_radius(d.visual_center[1])
                (cx, cy), _ = refine_ball_center(frame, d.visual_center, exp_r)
                vx, vy = d.visual_center
                if np.hypot(cx - vx, cy - vy) > 1.2 * max(exp_r, 1.0):
                    cx, cy = vx, vy   # reject an implausible jump
                center_by_frame[idx] = (float(cx), float(cy))
            idx += 1
    finally:
        cap.release()

    return np.array(world_all), frames_all, model, radius_by_frame, center_by_frame


def main() -> None:
    st.set_page_config(page_title="Better Bowl", page_icon=":bowling:")
    st.title("Better Bowl")
    st.caption("Upload your shot. Tap 5 calibration points. Get your trajectory.")

    uploaded = st.file_uploader("Upload your bowling shot", type=["mp4", "mov"])
    if uploaded is None:
        return

    video_path = _save_upload_to_temp(uploaded)
    total_frames = _frame_count(video_path)

    # Reference-calibration shortcut for the bundled sample video.
    ref_key = next((k for k in _REFERENCE_CALIB if k in uploaded.name), None)
    use_reference = False
    if ref_key is not None:
        use_reference = st.checkbox(
            f"Use reference calibration for the sample video ({ref_key}) — "
            "skips manual clicking",
            value=True,
        )

    if use_reference and ref_key is not None:
        calib_pts = _REFERENCE_CALIB[ref_key]
        st.session_state.calibration_confirmed = True
    else:
        default_idx = min(total_frames - 1, max(0, total_frames // 4))
        frame_idx = st.slider(
            "Calibration frame (slide to a clean lane view with no bowler in shot)",
            min_value=0,
            max_value=max(total_frames - 1, 0),
            value=default_idx,
        )
        if st.session_state.get("calib_frame_idx") != frame_idx:
            _reset_lane_calibration()
            st.session_state.calib_frame_idx = frame_idx

        frame = _extract_frame_at(video_path, frame_idx)
        if frame is None:
            st.error(_GENERIC_ERROR)
            return
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        corners: dict[str, tuple[float, float]] = st.session_state.setdefault("lane_corners", {})

        st.write(
            "Mark the **4 corners of the lane**: the two foul-line corners and the "
            "two back corners by the pins. Try auto-detect first, then fix any that are off."
        )
        if st.button("Try auto-detect lane"):
            quad = detect_lane_quad(frame)
            if quad is not None:
                bl, br, tr, tl = quad
                st.session_state.lane_corners = {"BL": bl, "BR": br, "TR": tr, "TL": tl}
                st.session_state.pop("corner_target", None)
                st.rerun()
            else:
                st.warning("Couldn't auto-detect the lane — click the 4 corners yourself.")

        # Which corner are we placing? An explicit nudge target, else the next missing one.
        target = st.session_state.get("corner_target")
        if target is None and len(corners) < len(_LANE_CORNERS):
            target = next(c for c in _LANE_CORNERS if c not in corners)

        if target is not None:
            st.subheader(f"Place corner: {target}")
            st.write(_LANE_CORNER_HELP[target])
            pt = _zoom_capture_point(
                _draw_quad_overlay(frame_rgb, corners), frame.shape,
                f"corner_{target}", _LANE_CORNER_HELP[target],
            )
            if pt is not None:
                corners[target] = pt
                st.session_state.lane_corners = corners
                st.session_state.pop("corner_target", None)
                st.rerun()
            return

        # All 4 placed — preview + nudge + confirm.
        calib_pts = build_calib_pts_from_lane_quad(
            corners["BL"], corners["BR"], corners["TR"], corners["TL"],
        )
        preview = _draw_calibration_preview(frame_rgb, calib_pts)
        st.subheader("Calibration preview")
        st.write(
            "Cyan box = the lane the app will use. Magenta = derived pin positions. "
            "If the box hugs the lane, run the analysis; otherwise fix a corner."
        )
        st.image(preview if preview is not None else _draw_quad_overlay(frame_rgb, corners),
                 width=_DISPLAY_WIDTH, caption="Calibration preview")

        if not st.session_state.get("calibration_confirmed", False):
            fix = st.selectbox("Fix a corner", ["(none)"] + _LANE_CORNERS, index=0)
            c1, c2 = st.columns(2)
            if c1.button("Looks right - run analysis"):
                st.session_state.calibration_confirmed = True
                st.rerun()
            if c2.button("Start over"):
                _reset_lane_calibration()
                st.rerun()
            if fix != "(none)":
                st.session_state.corner_target = fix
                corners.pop(fix, None)
                st.session_state.lane_corners = corners
                st.rerun()
            return

    output_dir = Path(tempfile.mkdtemp(prefix="bowlbetter_"))
    with st.spinner("Tracking the ball..."):
        raw_xy, raw_frames, size_model, radius_by_frame, center_by_frame = (
            _detect_world_trajectory(video_path, calib_pts)
        )

    if len(raw_xy) == 0:
        st.error(_GENERIC_ERROR)
        return

    # Hard kinematic gate: drop out-of-lane false positives + backward jumps,
    # THEN fit. This is what keeps the full foul-line-to-pins trajectory instead
    # of the partial one the legacy physics-correction stage produces.
    clean_xy, clean_frames = gate_detections(raw_xy, raw_frames)
    if len(clean_xy) < 4:
        st.error(
            "Tracked the ball but too few points survived physics checks to "
            "draw a trajectory. Try a clearer shot or a different calibration frame."
        )
        return

    fps = get_fps(video_path)
    m = trajectory_metrics(clean_xy, clean_frames, fps)
    prof = speed_profile(clean_xy, clean_frames, fps)
    bp = (m["breakpoint_x_ft"], m["breakpoint_y_ft"])

    plot_path = output_dir / f"{video_path.stem}_trajectory.png"
    fig = plot_top_down(clean_xy, m["smoothed_xy"], bp, m["entry_angle_deg"], plot_path)
    plt.close(fig)

    st.subheader("Results")

    # --- Headline metrics ---
    r1 = st.columns(3)
    r1[0].metric("Entry angle", f"{m['entry_angle_deg']:.1f}°")
    r1[1].metric("Entry board", f"{m['entry_board']:.0f}")
    r1[2].metric("Total hook", f"{m['total_hook_ft']:.2f} ft")
    r2 = st.columns(3)
    r2[0].metric("Release speed", f"{m['release_speed_mph']:.1f} mph")
    r2[1].metric("Entry speed", f"{m['entry_speed_mph']:.1f} mph")
    r2[2].metric("Avg speed", f"{m['avg_speed_mph']:.1f} mph")
    r3 = st.columns(3)
    r3[0].metric("Breakpoint", f"({bp[0]:+.2f}, {bp[1]:.0f} ft)")
    r3[1].metric("Max speed", f"{m['max_speed_mph']:.1f} mph")
    r3[2].metric("Tracked points", f"{m['n_points']}")
    st.caption(
        f"{len(raw_frames)} raw detections; {len(clean_xy)} passed physics gating "
        f"(in-lane, moving down-lane). Trajectory spans "
        f"y = {m['y_min_ft']:.0f}-{m['y_max_ft']:.0f} ft."
    )

    # --- Annotated tracking video (ball + path + top-down minimap) ---
    st.subheader("Tracked video")
    try:
        with st.spinner("Rendering tracked video..."):
            # Draw the SMOOTH fitted trajectory, not the jittery raw detections:
            # the ball glides along one clean curve and the trail is smooth.
            dense_frames, dense_world = densify_trajectory(clean_xy, clean_frames, fps)
            # Circle size = a single smooth perspective curve fit to the MEASURED
            # radii (exponential shrink with distance). Tight at the back AND
            # consistent — no per-frame pulsing from detection noise.
            clean_radii = np.array([radius_by_frame.get(int(f), np.nan) for f in clean_frames])
            ok_r = ~np.isnan(clean_radii)
            if ok_r.sum() >= 3:
                dense_radii = smooth_radius_curve(
                    clean_xy[ok_r, 1], clean_radii[ok_r], dense_world[:, 1]
                )
            else:
                dense_radii = None
            H_w2i = np.linalg.inv(compute_homography(calib_pts, WORLD_POINTS))

            # Backbone center: smooth + monotonic, from the world trajectory.
            # center = lane-contact projected, lifted one radius to the ball center.
            contact_dense = np.array([apply_homography(H_w2i, w) for w in dense_world])
            if dense_radii is not None:
                radii_dense = dense_radii
            else:
                radii_dense = np.array([size_model.expected_radius(c[1]) for c in contact_dense])
            center0 = np.column_stack([contact_dense[:, 0], contact_dense[:, 1] - radii_dense])

            # Refinement as a SMALL, smooth correction toward the true ball center
            # (the blur trail drags the raw detection off-center). A low-order fit
            # of the per-frame offset keeps the monotonic backbone intact.
            frame_to_i = {int(f): i for i, f in enumerate(dense_frames)}
            off_f, off_dx, off_dy = [], [], []
            for f in clean_frames:
                fi = int(f)
                if fi in center_by_frame and fi in frame_to_i:
                    rc = center_by_frame[fi]
                    i = frame_to_i[fi]
                    off_f.append(fi)
                    off_dx.append(rc[0] - center0[i, 0])
                    off_dy.append(rc[1] - center0[i, 1])
            centers = center0.copy()
            if len(off_f) >= 4:
                off_f = np.array(off_f, float)
                px = np.polyfit(off_f, np.array(off_dx), 2)
                py = np.polyfit(off_f, np.array(off_dy), 2)
                centers[:, 0] += np.polyval(px, dense_frames.astype(float))
                centers[:, 1] += np.polyval(py, dense_frames.astype(float))

            track = {}
            for i, (f, w) in enumerate(zip(dense_frames, dense_world)):
                r = float(radii_dense[i])
                center = (float(centers[i, 0]), float(centers[i, 1]))
                track[int(f)] = (center, (float(w[0]), float(w[1])), r)

            # Trim to the throw window so the clip is the action, not empty lane.
            f_lo = int(dense_frames[0]) - 20
            f_hi = int(dense_frames[-1]) + 25
            video_out = output_dir / f"{video_path.stem}_tracked.mp4"
            render_analysis_video(
                video_path, video_out, calib_pts, track, fps=fps,
                start_frame=max(0, f_lo), end_frame=f_hi,
            )
        st.video(str(video_out))
        st.caption(
            "Green circle = tracked ball. Cyan line = trajectory drawing itself. "
            "Top-right = top-down view building up as the ball travels."
        )
    except Exception as e:  # rendering is a bonus; never block the metrics
        st.warning(f"Couldn't render the tracked video ({e}). Showing the plot only.")

    # --- Top-down trajectory plot ---
    st.subheader("Top-down trajectory")
    st.image(str(plot_path))

    # --- Speed vs distance graph ---
    st.subheader("Speed down the lane")
    if len(prof["y_ft"]) >= 3:
        fig2, ax = plt.subplots(figsize=(7, 3))
        ax.scatter(prof["raw_y_ft"], prof["speed_mph_raw"], s=14, alpha=0.30,
                   color="tab:blue", label="per-frame (raw)")
        ax.plot(prof["y_ft"], prof["speed_mph"], color="tab:red", lw=2,
                label="physics model")
        ax.set_xlabel("distance down lane (ft)")
        ax.set_ylabel("ball speed (mph)")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption(
            "Red line = constant-deceleration physics fit (the reliable speed). "
            "Blue dots = noisy frame-to-frame estimates. The ball slows from "
            "release to the pins."
        )
    else:
        st.info("Not enough points for a speed graph.")

    # --- Full per-point data + CSV download ---
    st.subheader("All the data")
    times = (clean_frames - clean_frames[0]) / fps
    board = 20.0 - (clean_xy[:, 0] * 12.0) / (41.5 / 39.0)
    data = pd.DataFrame({
        "frame": clean_frames,
        "time_s": np.round(times, 3),
        "x_ft": np.round(clean_xy[:, 0], 3),
        "y_ft": np.round(clean_xy[:, 1], 2),
        "board": np.round(board, 1),
    })
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Download data (CSV)",
        data.to_csv(index=False),
        file_name=f"{video_path.stem}_data.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
